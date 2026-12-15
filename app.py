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
    page_title="Adult Census Income | Klasifikasi Pendapatan",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 2.5rem;
    max-width: 1200px;
}
h1 {
    font-size: 1.9rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em;
    margin-bottom: 0.25rem !important;
}
h2, h3 {
    letter-spacing: -0.01em;
    font-weight: 600 !important;
}
[data-testid="stMetricValue"] {
    font-size: 1.65rem;
    font-weight: 700;
}
[data-testid="stSidebar"] {
    border-right: 1px solid rgba(148, 163, 184, 0.2);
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
def get_default_bundle() -> tuple[dict, str]:
    """Load pre-trained bundle or retrain once if sklearn version differs."""
    return load_or_train_bundle()


def render_metric_box(label: str, value: str, delta: str | None = None) -> None:
    """Render a native bordered metric card."""
    with st.container(border=True):
        st.metric(label=label, value=value, delta=delta, delta_color="off")


def render_overview_page(raw_df: pd.DataFrame, quality: dict, bundle: dict) -> None:
    """Render Project Overview, KPIs, Interactive Data Explorer, and Data Dictionary."""
    st.title("Adult Census Income Prediction")
    st.caption(
        "Klasifikasi pendapatan tahunan individu (>50K atau <=50K USD) berdasarkan data sensus penduduk AS (UCI Adult Dataset)."
    )

    pos_count = int((raw_df["income"] == ">50K").sum())
    pos_pct = pos_count / len(raw_df) * 100
    best_name = bundle["best_model_name"]
    best_auc = bundle["evaluations"][best_name]["roc_auc"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_box("Total Data", f"{quality['rows']:,}", f"{quality['duplicates']} baris duplikat")
    with c2:
        render_metric_box("Jumlah Kolom", f"{quality['cols']}", "14 fitur & 1 target")
    with c3:
        render_metric_box("Proporsi >50K", f"{pos_pct:.1f}%", f"{pos_count:,} individu")
    with c4:
        render_metric_box("Model Terbaik", best_name, f"ROC-AUC {best_auc:.4f}")

    st.divider()
    st.subheader("Eksplorasi Dataset")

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
    st.dataframe(filtered.head(max_rows), width="stretch", hide_index=True)

    col_dl, _ = st.columns([1, 3])
    with col_dl:
        st.download_button(
            "Unduh Data Terfilter (CSV)",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="adult_census_filtered.csv",
            mime="text/csv",
            width="stretch",
        )

    with st.expander("Kamus Data (Deskripsi Fitur)", expanded=False):
        st.dataframe(pd.DataFrame(FEATURE_DESCRIPTIONS), width="stretch", hide_index=True)


def render_eda_page(raw_df: pd.DataFrame, quality: dict) -> None:
    """Render Standard & In-Depth Exploratory Data Analysis."""
    st.title("Exploratory Data Analysis")
    st.caption("Pemeriksaan kualitas data, distribusi fitur numerik & kategorikal, serta korelasi terhadap pendapatan.")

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
            render_metric_box("Total Baris Mentah", f"{quality['rows']:,}")
        with m2:
            render_metric_box("Missing Values ('?')", f"{quality['total_missing_cells']:,}", "Pada 3 kolom kategorikal")
        with m3:
            render_metric_box("Baris Duplikat", f"{quality['duplicates']:,}", "Dihapus saat preprocessing")

        st.markdown("#### Ringkasan Kelengkapan Kolom")
        st.dataframe(quality["missing_table"], width="stretch", hide_index=True)

    with tab2:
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

        st.markdown(f"#### Statistik Deskriptif: `{selected_num}`")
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
            top_n = st.slider("Top Kategori", min_value=2, max_value=20, value=12)

        count_chart, rate_chart = plot_categorical_vs_income(raw_df, selected_cat, top_n=top_n)
        left, right = st.columns(2)
        with left:
            with st.container(border=True):
                st.altair_chart(count_chart, width="stretch")
        with right:
            with st.container(border=True):
                st.altair_chart(rate_chart, width="stretch")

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

        st.markdown("#### Ringkasan Temuan EDA")
        st.markdown(
            """
            - **Ketidakseimbangan Kelas:** Sekitar 75.9% data berada pada kelas `<=50K` dan 24.1% pada kelas `>50K`, sehingga evaluasi perlu memperhatikan Precision, Recall, F1-Score, dan ROC-AUC selain Accuracy.
            - **Pendidikan & Jam Kerja:** Tingkat pendidikan (`education_num`) dan jam kerja mingguan (`hours_per_week`) berkorelasi positif terhadap peluang pendapatan `>50K`.
            - **Status & Jabatan:** Individu dengan status `Married-civ-spouse` serta jabatan `Exec-managerial` dan `Prof-specialty` memiliki persentase `>50K` tertinggi.
            - **Capital Gain:** Nilai `capital_gain > 0` menjadi indikator kuat pendapatan tinggi.
            - **Bobot Sensus (`fnlwgt`):** Korelasi terhadap target mendekati nol (`-0.01`), sehingga tidak digunakan untuk prediksi individu.
            """
        )


def render_preprocessing_page(raw_df: pd.DataFrame, bundle: dict) -> None:
    """Render Preprocessing & Feature Engineering pipeline walkthrough."""
    st.title("Preprocessing & Feature Engineering")
    st.caption("Tahapan pembersihan data, seleksi fitur, dan transformasi sebelum pelatihan model.")

    split = bundle["split_info"]
    cfg = bundle["config"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_box("Data Bersih", f"{split['total_cleaned_rows']:,}", "Setelah hapus duplikat")
    with c2:
        render_metric_box("Data Latih", f"{split['train_rows']:,}", f"Rasio >50K: {split['train_positive_rate']*100:.2f}%")
    with c3:
        render_metric_box("Data Uji", f"{split['test_rows']:,}", f"Rasio >50K: {split['test_positive_rate']*100:.2f}%")
    with c4:
        render_metric_box("Total Fitur Encoded", f"{split['encoded_feature_count']}", "Hasil One-Hot Encoding")

    st.divider()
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

    st.divider()
    st.subheader("Pratinjau Data Sebelum & Sesudah Preprocessing")
    cleaned_preview = prepare_features_df(raw_df, missing_strategy=cfg["missing_strategy"])

    tab_before, tab_after = st.tabs(["Data Mentah (15 Kolom)", "Data Siap Model (14 Kolom)"])
    with tab_before:
        st.dataframe(raw_df.head(15), width="stretch", hide_index=True)
    with tab_after:
        st.dataframe(cleaned_preview[FEATURE_COLUMNS + ["income"]].head(15), width="stretch", hide_index=True)


def render_modeling_page(raw_df: pd.DataFrame) -> None:
    """Render Model Leaderboard, Detailed Metrics, Curves, and Interactive Experiment Lab."""
    st.title("Model Training & Evaluation Metrics")
    st.caption("Perbandingan empat algoritma klasifikasi beserta metrik evaluasi pada data uji.")

    if "active_bundle" not in st.session_state:
        default_bundle, source = get_default_bundle()
        st.session_state["active_bundle"] = default_bundle
        st.session_state["bundle_source"] = source

    bundle = st.session_state["active_bundle"]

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
            if st.button("Latih Ulang Model", type="primary", width="stretch"):
                with st.spinner("Melatih 4 model..."):
                    st.session_state["active_bundle"] = train_and_evaluate_all(
                        raw_df=raw_df,
                        test_size=test_size,
                        missing_strategy=missing_strategy,
                        use_balanced_weights=balanced,
                    )
                    st.session_state["bundle_source"] = "custom"
                    st.rerun()
        with b2:
            if st.button("Reset Default", width="stretch"):
                default_bundle, source = get_default_bundle()
                st.session_state["active_bundle"] = default_bundle
                st.session_state["bundle_source"] = source
                st.rerun()

    bundle = st.session_state["active_bundle"]
    leaderboard_df = bundle["leaderboard"].copy()
    best_name = bundle["best_model_name"]
    best_ev = bundle["evaluations"][best_name]

    st.info(
        f"Model terbaik berdasarkan ROC-AUC dan F1-Score: **{best_name}** "
        f"(ROC-AUC: {best_ev['roc_auc']:.4f} | Accuracy: {best_ev['accuracy']*100:.2f}%)"
    )

    fmt_lb = leaderboard_df.copy()
    for col in ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]:
        fmt_lb[col] = fmt_lb[col].map(lambda v: f"{v:.4f}")
    fmt_lb["Train Time (s)"] = fmt_lb["Train Time (s)"].map(lambda v: f"{v:.2f}s")

    st.subheader("Perbandingan Model")
    st.dataframe(fmt_lb, width="stretch", hide_index=True)
    with st.container(border=True):
        st.altair_chart(plot_model_comparison(leaderboard_df), width="stretch")

    st.divider()
    st.subheader("Inspeksi Detail Model")
    model_names = leaderboard_df["Model"].tolist()
    selected_model = st.selectbox("Pilih Model", model_names, index=0)
    ev = bundle["evaluations"][selected_model]

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_metric_box("Accuracy", f"{ev['accuracy']*100:.2f}%")
    with k2:
        render_metric_box("Precision (>50K)", f"{ev['precision']*100:.2f}%")
    with k3:
        render_metric_box("Recall (>50K)", f"{ev['recall']*100:.2f}%")
    with k4:
        render_metric_box("F1-Score", f"{ev['f1_score']*100:.2f}%")
    with k5:
        render_metric_box("ROC-AUC", f"{ev['roc_auc']:.4f}")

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


def render_prediction_page(raw_df: pd.DataFrame) -> None:
    """Render Live Individual Prediction, Batch CSV Prediction, and Deployment Info."""
    st.title("Prediksi & Deployment")
    st.caption("Simulasi prediksi pendapatan individu secara langsung maupun prediksi massal via file CSV.")

    if "active_bundle" not in st.session_state:
        default_bundle, source = get_default_bundle()
        st.session_state["active_bundle"] = default_bundle
        st.session_state["bundle_source"] = source

    bundle = st.session_state["active_bundle"]
    cat_opts = bundle["category_options"]
    model_names = bundle["leaderboard"]["Model"].tolist()

    tab_single, tab_batch, tab_deploy = st.tabs(
        ["Prediksi Individu", "Prediksi Batch (CSV)", "Informasi Deployment"]
    )

    with tab_single:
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
            submitted = st.form_submit_button("Prediksi Pendapatan", type="primary", width="stretch")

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

            st.subheader("Hasil Prediksi")
            with st.container(border=True):
                if pred_label == ">50K":
                    st.success(
                        f"**Hasil: Pendapatan >$50,000 / tahun (`>50K`)** — "
                        f"Probabilitas sebesar **{prob_high*100:.2f}%** menggunakan model **{chosen_model}**."
                    )
                else:
                    st.warning(
                        f"**Hasil: Pendapatan <=$50,000 / tahun (`<=50K`)** — "
                        f"Probabilitas `>50K` sebesar **{prob_high*100:.2f}%** (di bawah threshold {threshold*100:.0f}%)."
                    )

                m1, m2, m3 = st.columns(3)
                with m1:
                    st.metric("Probabilitas >50K", f"{prob_high*100:.2f}%")
                with m2:
                    st.metric("Probabilitas <=50K", f"{prob_low*100:.2f}%")
                with m3:
                    st.metric("Skor Pendidikan", f"{int(input_df['education_num'].iloc[0])} / 16", education)

                st.progress(min(max(prob_high, 0.0), 1.0), text=f"Keyakinan Kelas >50K: {prob_high*100:.1f}%")

            with st.container(border=True):
                st.altair_chart(
                    plot_profile_benchmark(input_df.iloc[0], bundle["profile_benchmarks"]),
                    width="stretch",
                )

    with tab_batch:
        st.write("Unggah file CSV dengan format kolom sensus untuk memprediksi banyak data sekaligus.")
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
                        render_metric_box("Total Data", f"{len(result_df):,}")
                    with b2:
                        render_metric_box("Prediksi >50K", f"{int((preds == '>50K').sum()):,}")
                    with b3:
                        render_metric_box("Prediksi <=50K", f"{int((preds == '<=50K').sum()):,}")

                    st.dataframe(result_df.head(50), width="stretch", hide_index=True)
                    st.download_button(
                        "Unduh Hasil Prediksi (CSV)",
                        data=result_df.to_csv(index=False).encode("utf-8"),
                        file_name="adult_batch_predictions.csv",
                        mime="text/csv",
                        type="primary",
                    )
            except Exception as exc:
                st.error(f"Gagal memproses file CSV: {exc}")

    with tab_deploy:
        st.subheader("Status Deployment")
        d1, d2 = st.columns(2)
        with d1:
            render_metric_box("Status Model", "Aktif & Siap Pakai")
        with d2:
            render_metric_box("Versi scikit-learn", bundle["sklearn_version"])

        st.markdown(
            """
            **Arsitektur Hosting Gratis:**
            - Source code dan dataset di-hosting di GitHub (`setyawankelvin14/adult-census-income-streamlit`).
            - Aplikasi di-deploy melalui **Streamlit Community Cloud** dengan file utama `app.py` dan dependensi di `requirements.txt`.
            - Setiap pembaruan pada branch `main` di GitHub akan otomatis memperbarui aplikasi live.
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
        st.markdown("### Adult Census Income")
        st.caption("Klasifikasi Pendapatan (>50K vs <=50K)")
        st.divider()
        page = st.radio(
            "Menu",
            [
                "Overview & Dataset",
                "Exploratory Data Analysis",
                "Preprocessing & Features",
                "Model & Evaluation Metrics",
                "Prediksi & Deployment",
            ],
            index=0,
        )
        st.divider()
        best_m = active_bundle["best_model_name"]
        best_auc = active_bundle["evaluations"][best_m]["roc_auc"]
        st.caption("Ringkasan Model")
        st.write(f"Dataset: **{len(raw_df):,}** baris")
        st.write(f"Model Terbaik: **{best_m}**")
        st.write(f"ROC-AUC: **{best_auc:.4f}**")

    if page == "Overview & Dataset":
        render_overview_page(raw_df, quality, active_bundle)
    elif page == "Exploratory Data Analysis":
        render_eda_page(raw_df, quality)
    elif page == "Preprocessing & Features":
        render_preprocessing_page(raw_df, active_bundle)
    elif page == "Model & Evaluation Metrics":
        render_modeling_page(raw_df)
    elif page == "Prediksi & Deployment":
        render_prediction_page(raw_df)


if __name__ == "__main__":
    main()
