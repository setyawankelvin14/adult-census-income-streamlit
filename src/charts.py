"""Interactive Altair visualizations for EDA, model metrics, clustering, and predictions."""

from __future__ import annotations

from typing import Any

import altair as alt
import numpy as np
import pandas as pd

from src.data_loader import EDUCATION_ORDER

INCOME_DOMAIN = ["<=50K", ">50K"]
INCOME_COLORS = ["#94A3B8", "#2563EB"]
MODEL_PALETTE = ["#2563EB", "#10B981", "#4F46E5", "#F59E0B", "#64748B"]


def _style_chart(chart: alt.Chart, is_facet: bool = False) -> alt.Chart:
    """Apply consistent typography, gridlines, and borderless framing to Altair charts."""
    styled = chart.configure_title(
        font="Inter, sans-serif",
        fontSize=15,
        fontWeight=600,
        color="#0F172A",
        anchor="start",
        offset=12,
    ).configure_axis(
        labelFont="Inter, sans-serif",
        titleFont="Inter, sans-serif",
        labelColor="#475569",
        titleColor="#334155",
        labelFontSize=11,
        titleFontSize=12,
        titleFontWeight=600,
        gridColor="#F1F5F9",
        domainColor="#CBD5E1",
        tickColor="#CBD5E1",
    ).configure_legend(
        labelFont="Inter, sans-serif",
        titleFont="Inter, sans-serif",
        labelColor="#334155",
        titleColor="#0F172A",
        orient="top",
    )
    if not is_facet:
        styled = styled.configure_view(strokeWidth=0)
    return styled


def plot_home_model_ranking(leaderboard_df: pd.DataFrame) -> alt.Chart:
    """Compact horizontal bar chart of ROC-AUC across trained models for Beranda."""
    df = leaderboard_df[["Model", "ROC-AUC", "Accuracy"]].copy()
    df["Label"] = df["ROC-AUC"].map(lambda v: f"{v:.4f}")
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, size=24)
        .encode(
            x=alt.X("ROC-AUC:Q", scale=alt.Scale(domain=[0, 1.05]), title="Skor ROC-AUC"),
            y=alt.Y("Model:N", sort="-x", title=None),
            color=alt.Color("Model:N", scale=alt.Scale(range=MODEL_PALETTE), legend=None),
            tooltip=[
                "Model",
                alt.Tooltip("ROC-AUC:Q", format=".4f"),
                alt.Tooltip("Accuracy:Q", format=".4f"),
            ],
        )
    )
    text = bars.mark_text(align="left", dx=6, fontSize=11, fontWeight=600, color="#0F172A").encode(text="Label:N")
    return _style_chart((bars + text).properties(height=240, title="Performa Model (ROC-AUC)"))


def plot_home_education_rate(raw_df: pd.DataFrame) -> alt.Chart:
    """Show >50K income probability across ordered education levels."""
    sub = raw_df[["education", "income"]].copy()
    stats = (
        sub.groupby("education", as_index=False)
        .agg(
            Total=("income", "count"),
            HighRate=("income", lambda s: float((s == ">50K").mean() * 100)),
        )
    )
    order = [e for e in EDUCATION_ORDER if e in stats["education"].values]
    bars = (
        alt.Chart(stats)
        .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5, color="#10B981")
        .encode(
            x=alt.X("HighRate:Q", scale=alt.Scale(domain=[0, 100]), title="Persentase Pendapatan >50K (%)"),
            y=alt.Y("education:N", sort=order[::-1], title=None),
            tooltip=[
                alt.Tooltip("education:N", title="Pendidikan"),
                alt.Tooltip("Total:Q", title="Total Sampel", format=","),
                alt.Tooltip("HighRate:Q", title="Rasio >50K (%)", format=".1f"),
            ],
        )
    )
    return _style_chart(bars.properties(height=280, title="Peluang Pendapatan >50K per Tingkat Pendidikan"))


def plot_target_distribution(df: pd.DataFrame) -> alt.Chart:
    """Donut chart of target income class counts and proportions."""
    counts = (
        df["income"]
        .value_counts()
        .reindex(INCOME_DOMAIN, fill_value=0)
        .rename_axis("Income")
        .reset_index(name="Jumlah")
    )
    counts["Persentase"] = (counts["Jumlah"] / counts["Jumlah"].sum() * 100).round(2)
    counts["Label"] = counts.apply(lambda r: f"{r['Income']}: {r['Persentase']:.1f}%", axis=1)

    donut = (
        alt.Chart(counts)
        .mark_arc(innerRadius=62, outerRadius=108, cornerRadius=4)
        .encode(
            theta=alt.Theta("Jumlah:Q"),
            color=alt.Color("Income:N", scale=alt.Scale(domain=INCOME_DOMAIN, range=INCOME_COLORS), title="Pendapatan"),
            tooltip=["Income", alt.Tooltip("Jumlah:Q", format=","), alt.Tooltip("Persentase:Q", format=".2f")],
        )
    )
    text = (
        alt.Chart(counts)
        .mark_text(radius=128, fontSize=12, fontWeight=600, color="#0F172A")
        .encode(theta=alt.Theta("Jumlah:Q", stack=True), text="Label:N")
    )
    return _style_chart((donut + text).properties(height=300, title="Proporsi Kelas Target (Income)"))


def plot_missing_values(missing_df: pd.DataFrame) -> alt.Chart:
    """Horizontal bar chart of columns containing missing '?' values."""
    filtered = missing_df[missing_df["Total Missing"] > 0].copy()
    if filtered.empty:
        filtered = pd.DataFrame({"Kolom": ["Tidak ada missing"], "Total Missing": [0], "Persentase (%)": [0.0]})

    chart = (
        alt.Chart(filtered)
        .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, color="#F59E0B", size=28)
        .encode(
            x=alt.X("Total Missing:Q", title="Jumlah Missing ('?')"),
            y=alt.Y("Kolom:N", sort="-x", title=None),
            tooltip=["Kolom", alt.Tooltip("Total Missing:Q", format=","), "Persentase (%)"],
        )
        .properties(height=260, title="Deteksi Missing Values ('?') pada Data Mentah")
    )
    return _style_chart(chart)


def plot_numeric_histogram(df: pd.DataFrame, column: str, bins: int = 25) -> alt.Chart:
    """Pre-binned histogram comparing a numeric feature across income classes."""
    sub = df[[column, "income"]].dropna().copy()
    edges = np.histogram_bin_edges(sub[column].to_numpy(), bins=bins)
    rows = []
    for label in INCOME_DOMAIN:
        vals = sub.loc[sub["income"] == label, column].to_numpy()
        hist, _ = np.histogram(vals, bins=edges)
        for i, count in enumerate(hist):
            rows.append(
                {
                    "bin_start": float(edges[i]),
                    "bin_end": float(edges[i + 1]),
                    "Income": label,
                    "Jumlah": int(count),
                }
            )
    hist_df = pd.DataFrame(rows)

    chart = (
        alt.Chart(hist_df)
        .mark_bar(opacity=0.75)
        .encode(
            x=alt.X("bin_start:Q", bin="binned", title=column),
            x2="bin_end:Q",
            y=alt.Y("Jumlah:Q", stack=None, title="Frekuensi"),
            color=alt.Color("Income:N", scale=alt.Scale(domain=INCOME_DOMAIN, range=INCOME_COLORS), title="Income"),
            tooltip=[
                "Income",
                alt.Tooltip("bin_start:Q", title="Dari", format=".1f"),
                alt.Tooltip("bin_end:Q", title="Sampai", format=".1f"),
                alt.Tooltip("Jumlah:Q", format=","),
            ],
        )
        .properties(height=320, title=f"Distribusi {column} berdasarkan Income")
    )
    return _style_chart(chart)


def plot_numeric_boxplot(df: pd.DataFrame, column: str) -> alt.Chart:
    """Boxplot comparing numeric feature spread across income classes (sampled for speed)."""
    sample = df[[column, "income"]].dropna()
    if len(sample) > 4000:
        sample = sample.sample(4000, random_state=42)

    chart = (
        alt.Chart(sample)
        .mark_boxplot(extent="min-max", size=48)
        .encode(
            x=alt.X("income:N", sort=INCOME_DOMAIN, title="Kelas Pendapatan"),
            y=alt.Y(f"{column}:Q", title=column),
            color=alt.Color("income:N", scale=alt.Scale(domain=INCOME_DOMAIN, range=INCOME_COLORS), legend=None),
        )
        .properties(height=320, title=f"Sebaran (Boxplot) {column} vs Income")
    )
    return _style_chart(chart)


def plot_categorical_vs_income(df: pd.DataFrame, column: str, top_n: int = 12) -> tuple[alt.Chart, alt.Chart]:
    """Return count stacked bar and >50K rate bar charts for a categorical feature."""
    sub = df[[column, "income"]].copy()
    sub[column] = sub[column].replace("?", "Unknown / ?").fillna("Unknown / ?")
    top_cats = sub[column].value_counts().head(top_n).index.tolist()
    sub = sub[sub[column].isin(top_cats)]

    grouped = sub.groupby([column, "income"], as_index=False).size().rename(columns={"size": "Jumlah"})
    totals = sub.groupby(column, as_index=False).agg(
        Total=("income", "count"),
        HighRate=("income", lambda s: float((s == ">50K").mean() * 100)),
    )
    order = totals.sort_values("HighRate", ascending=False)[column].tolist()

    count_chart = (
        alt.Chart(grouped)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        .encode(
            x=alt.X("Jumlah:Q", title="Jumlah Individu"),
            y=alt.Y(f"{column}:N", sort=order, title=None),
            color=alt.Color("income:N", scale=alt.Scale(domain=INCOME_DOMAIN, range=INCOME_COLORS), title="Income"),
            tooltip=[column, "income", alt.Tooltip("Jumlah:Q", format=",")],
        )
        .properties(height=max(260, len(order) * 26), title=f"Jumlah Individu per {column}")
    )

    rate_chart = (
        alt.Chart(totals)
        .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, color="#2563EB")
        .encode(
            x=alt.X("HighRate:Q", title="Persentase >50K (%)", scale=alt.Scale(domain=[0, 100])),
            y=alt.Y(f"{column}:N", sort=order, title=None),
            tooltip=[
                column,
                alt.Tooltip("Total:Q", title="Total Sampel", format=","),
                alt.Tooltip("HighRate:Q", title="Rasio >50K (%)", format=".2f"),
            ],
        )
        .properties(height=max(260, len(order) * 26), title=f"Rasio Pendapatan >50K (%) per {column}")
    )
    return _style_chart(count_chart), _style_chart(rate_chart)


def plot_correlation_heatmap(df: pd.DataFrame) -> alt.Chart:
    """Correlation matrix heatmap for numeric features and binary target."""
    num_df = df[["age", "fnlwgt", "education_num", "capital_gain", "capital_loss", "hours_per_week"]].copy()
    num_df["income_>50K"] = (df["income"] == ">50K").astype(int)
    corr = num_df.corr().round(2)
    corr_long = corr.reset_index().melt(id_vars="index", var_name="Fitur Y", value_name="Korelasi")
    corr_long = corr_long.rename(columns={"index": "Fitur X"})

    base = alt.Chart(corr_long).encode(
        x=alt.X("Fitur X:N", title=None),
        y=alt.Y("Fitur Y:N", title=None),
    )
    rect = base.mark_rect(cornerRadius=3).encode(
        color=alt.Color("Korelasi:Q", scale=alt.Scale(scheme="blueorange", domain=[-1, 1])),
        tooltip=["Fitur X", "Fitur Y", alt.Tooltip("Korelasi:Q", format=".2f")],
    )
    text = base.mark_text(fontSize=11, fontWeight="bold").encode(
        text=alt.Text("Korelasi:Q", format=".2f"),
        color=alt.condition("abs(datum.Korelasi) > 0.45", alt.value("white"), alt.value("#0F172A")),
    )
    return _style_chart((rect + text).properties(height=360, title="Matriks Korelasi Fitur Numerik & Target"))


def plot_model_comparison(leaderboard_df: pd.DataFrame) -> alt.Chart:
    """Grouped bar chart comparing core metrics across all trained models."""
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    melted = leaderboard_df.melt(id_vars=["Model"], value_vars=metrics, var_name="Metric", value_name="Score")

    chart = (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Metric:N", sort=metrics, title="Metrik Evaluasi"),
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1]), title="Skor"),
            xOffset="Model:N",
            color=alt.Color("Model:N", scale=alt.Scale(range=MODEL_PALETTE), title="Model"),
            tooltip=["Model", "Metric", alt.Tooltip("Score:Q", format=".4f")],
        )
        .properties(height=350, title="Perbandingan Metrik Evaluasi Seluruh Model")
    )
    return _style_chart(chart)


def plot_confusion_matrix(cm: list[list[int]]) -> alt.Chart:
    """Annotated 2x2 confusion matrix heatmap."""
    total = sum(sum(row) for row in cm)
    labels = [["True Negative (<=50K)", "False Positive (>50K)"], ["False Negative (<=50K)", "True Positive (>50K)"]]
    actual_names = ["Aktual <=50K", "Aktual >50K"]
    pred_names = ["Prediksi <=50K", "Prediksi >50K"]

    rows = []
    for i in range(2):
        for j in range(2):
            val = cm[i][j]
            pct = (val / total * 100) if total else 0.0
            rows.append(
                {
                    "Aktual": actual_names[i],
                    "Prediksi": pred_names[j],
                    "Jumlah": val,
                    "Kategori": labels[i][j],
                    "Label": f"{val:,}\n({pct:.1f}%)",
                }
            )
    cm_df = pd.DataFrame(rows)

    base = alt.Chart(cm_df).encode(
        x=alt.X("Prediksi:N", sort=pred_names, title="Label Prediksi"),
        y=alt.Y("Aktual:N", sort=actual_names, title="Label Aktual"),
    )
    rect = base.mark_rect(cornerRadius=4).encode(
        color=alt.Color("Jumlah:Q", scale=alt.Scale(scheme="blues"), legend=None),
        tooltip=["Kategori", alt.Tooltip("Jumlah:Q", format=",")],
    )
    text = base.mark_text(fontSize=14, fontWeight="bold", lineBreak="\n").encode(
        text="Label:N",
        color=alt.condition(f"datum.Jumlah > {total * 0.25}", alt.value("white"), alt.value("#0F172A")),
    )
    return _style_chart((rect + text).properties(height=320, title="Confusion Matrix"))


def plot_roc_curves(evaluations: dict[str, dict[str, Any]]) -> alt.Chart:
    """Overlay ROC curves for all evaluated models with AUC legend."""
    rows = []
    for name, ev in evaluations.items():
        auc_val = ev["roc_auc"]
        label = f"{name} (AUC = {auc_val:.3f})"
        for fpr, tpr in zip(ev["roc_curve"]["fpr"], ev["roc_curve"]["tpr"]):
            rows.append({"FPR": fpr, "TPR": tpr, "Model": label})
    roc_df = pd.DataFrame(rows)

    diag_df = pd.DataFrame({"FPR": [0.0, 1.0], "TPR": [0.0, 1.0]})
    diag = (
        alt.Chart(diag_df)
        .mark_line(strokeDash=[5, 5], color="#94A3B8")
        .encode(x="FPR:Q", y="TPR:Q")
    )
    curves = (
        alt.Chart(roc_df)
        .mark_line(strokeWidth=2.5)
        .encode(
            x=alt.X("FPR:Q", title="False Positive Rate"),
            y=alt.Y("TPR:Q", title="True Positive Rate (Recall)"),
            color=alt.Color("Model:N", scale=alt.Scale(range=MODEL_PALETTE), title="Model"),
            tooltip=["Model", alt.Tooltip("FPR:Q", format=".3f"), alt.Tooltip("TPR:Q", format=".3f")],
        )
    )
    return _style_chart((diag + curves).properties(height=340, title="Kurva ROC (Receiver Operating Characteristic)"))


def plot_pr_curves(evaluations: dict[str, dict[str, Any]]) -> alt.Chart:
    """Overlay Precision-Recall curves for all evaluated models."""
    rows = []
    for name, ev in evaluations.items():
        ap_val = ev["pr_auc"]
        label = f"{name} (PR-AUC = {ap_val:.3f})"
        for rec, prec in zip(ev["pr_curve"]["recall"], ev["pr_curve"]["precision"]):
            rows.append({"Recall": rec, "Precision": prec, "Model": label})
    pr_df = pd.DataFrame(rows)

    chart = (
        alt.Chart(pr_df)
        .mark_line(strokeWidth=2.5)
        .encode(
            x=alt.X("Recall:Q", title="Recall"),
            y=alt.Y("Precision:Q", title="Precision"),
            color=alt.Color("Model:N", scale=alt.Scale(range=MODEL_PALETTE), title="Model"),
            tooltip=["Model", alt.Tooltip("Recall:Q", format=".3f"), alt.Tooltip("Precision:Q", format=".3f")],
        )
        .properties(height=340, title="Kurva Precision-Recall")
    )
    return _style_chart(chart)


def plot_feature_importance(importance_df: pd.DataFrame, model_name: str) -> alt.Chart:
    """Horizontal bar chart of permutation feature importance."""
    top_df = importance_df.head(13).copy()
    chart = (
        alt.Chart(top_df)
        .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, color="#2563EB")
        .encode(
            x=alt.X("Importance:Q", title="Penurunan ROC-AUC saat Fitur Diacak"),
            y=alt.Y("Fitur:N", sort="-x", title=None),
            tooltip=[
                "Fitur",
                alt.Tooltip("Importance:Q", format=".4f"),
                alt.Tooltip("Std:Q", format=".4f"),
            ],
        )
        .properties(height=340, title=f"Permutation Feature Importance — {model_name}")
    )
    return _style_chart(chart)


def plot_profile_benchmark(user_row: pd.Series, benchmarks: dict[str, dict[str, float]]) -> alt.Chart:
    """Compare user's numeric inputs against dataset <=50K and >50K averages."""
    cols = ["age", "education_num", "hours_per_week", "net_capital"]
    labels = {
        "age": "Usia",
        "education_num": "Tingkat Pendidikan (1-16)",
        "hours_per_week": "Jam Kerja / Minggu",
        "net_capital": "Net Capital (USD)",
    }
    rows = []
    for col in cols:
        pos = benchmarks["positive_means"][col]
        neg = benchmarks["negative_means"][col]
        usr = float(user_row[col])
        max_val = max(abs(pos), abs(neg), abs(usr), 1.0)
        for group, val in [("Profil Anda", usr), ("Rata-rata >50K", pos), ("Rata-rata <=50K", neg)]:
            rows.append(
                {
                    "Fitur": labels[col],
                    "Kelompok": group,
                    "Nilai Asli": val,
                    "Skala Relatif": val / max_val * 100,
                }
            )
    bench_df = pd.DataFrame(rows)

    chart = (
        alt.Chart(bench_df)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        .encode(
            x=alt.X("Skala Relatif:Q", title="Skala Relatif terhadap Nilai Maksimum (%)"),
            y=alt.Y("Kelompok:N", title=None),
            color=alt.Color(
                "Kelompok:N",
                scale=alt.Scale(
                    domain=["Profil Anda", "Rata-rata >50K", "Rata-rata <=50K"],
                    range=["#2563EB", "#10B981", "#94A3B8"],
                ),
                legend=None,
            ),
            row=alt.Row("Fitur:N", title=None),
            tooltip=["Fitur", "Kelompok", alt.Tooltip("Nilai Asli:Q", format=",.1f")],
        )
        .properties(height=68, title="Perbandingan Profil Anda vs Rata-rata Dataset")
    )
    return _style_chart(chart, is_facet=True)


def plot_kmeans_silhouette(silhouette_df: pd.DataFrame) -> alt.Chart:
    """Area + line chart of Silhouette Score across K=2..7 for K-Means selection."""
    base = alt.Chart(silhouette_df).encode(
        x=alt.X("K:O", title="Jumlah Klaster (K)"),
        y=alt.Y("Silhouette Score:Q", title="Silhouette Score"),
        tooltip=["K", alt.Tooltip("Silhouette Score:Q", format=".4f")],
    )
    area = base.mark_area(
        line={"color": "#2563EB", "strokeWidth": 2.5},
        color=alt.Gradient(
            gradient="linear",
            stops=[
                alt.GradientStop(color="rgba(37, 99, 235, 0.25)", offset=0),
                alt.GradientStop(color="rgba(37, 99, 235, 0.02)", offset=1),
            ],
            x1=1,
            x2=1,
            y1=1,
            y2=0,
        ),
    )
    points = base.mark_circle(size=90, color="#1D4ED8", opacity=1)
    return _style_chart((area + points).properties(height=320, title="Evaluasi Silhouette Score (K = 2 sampai 7)"))


def plot_kmeans_scatter(scatter_sample: pd.DataFrame, x_col: str, y_col: str) -> alt.Chart:
    """Scatter plot of census individuals colored by K-Means cluster."""
    chart = (
        alt.Chart(scatter_sample)
        .mark_circle(size=45, opacity=0.65)
        .encode(
            x=alt.X(f"{x_col}:Q", title=x_col),
            y=alt.Y(f"{y_col}:Q", title=y_col),
            color=alt.Color("Klaster:N", scale=alt.Scale(range=["#2563EB", "#10B981", "#F59E0B"]), title="Klaster"),
            tooltip=["Klaster", x_col, y_col, "income"],
        )
        .properties(height=340, title=f"Sebaran Klaster: {x_col} vs {y_col}")
    )
    return _style_chart(chart)


def plot_kmeans_boxplot(scatter_sample: pd.DataFrame, y_col: str) -> alt.Chart:
    """Boxplot comparing numeric feature distribution across K-Means clusters."""
    chart = (
        alt.Chart(scatter_sample)
        .mark_boxplot(extent="min-max", size=42)
        .encode(
            x=alt.X("Klaster:N", title="Klaster"),
            y=alt.Y(f"{y_col}:Q", title=y_col),
            color=alt.Color("Klaster:N", scale=alt.Scale(range=["#2563EB", "#10B981", "#F59E0B"]), legend=None),
        )
        .properties(height=340, title=f"Distribusi {y_col} per Klaster")
    )
    return _style_chart(chart)
