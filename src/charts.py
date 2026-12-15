"""Interactive Altair visualizations for EDA, model metrics, and prediction insights."""

from __future__ import annotations

from typing import Any

import altair as alt
import numpy as np
import pandas as pd

INCOME_DOMAIN = ["<=50K", ">50K"]
INCOME_COLORS = ["#64748B", "#10B981"]


def plot_target_distribution(df: pd.DataFrame) -> alt.Chart:
    """Bar chart of target income class counts and proportions."""
    counts = (
        df["income"]
        .value_counts()
        .reindex(INCOME_DOMAIN, fill_value=0)
        .rename_axis("Income")
        .reset_index(name="Jumlah")
    )
    counts["Persentase"] = (counts["Jumlah"] / counts["Jumlah"].sum() * 100).round(2)
    counts["Label"] = counts.apply(lambda r: f"{r['Jumlah']:,} ({r['Persentase']:.1f}%)", axis=1)

    bars = (
        alt.Chart(counts)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=64)
        .encode(
            x=alt.X("Income:N", sort=INCOME_DOMAIN, title="Kelas Pendapatan"),
            y=alt.Y("Jumlah:Q", title="Jumlah Individu"),
            color=alt.Color("Income:N", scale=alt.Scale(domain=INCOME_DOMAIN, range=INCOME_COLORS), legend=None),
            tooltip=["Income", alt.Tooltip("Jumlah:Q", format=","), alt.Tooltip("Persentase:Q", format=".2f")],
        )
    )
    text = bars.mark_text(dy=-10, fontWeight="bold", fontSize=13).encode(text="Label:N")
    return (bars + text).properties(height=320, title="Distribusi Kelas Target (Income)")


def plot_missing_values(missing_df: pd.DataFrame) -> alt.Chart:
    """Horizontal bar chart of columns containing missing '?' values."""
    filtered = missing_df[missing_df["Total Missing"] > 0].copy()
    if filtered.empty:
        filtered = pd.DataFrame({"Kolom": ["Tidak ada missing"], "Total Missing": [0], "Persentase (%)": [0.0]})

    return (
        alt.Chart(filtered)
        .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, color="#F59E0B")
        .encode(
            x=alt.X("Total Missing:Q", title="Jumlah Missing ('?')"),
            y=alt.Y("Kolom:N", sort="-x", title="Kolom"),
            tooltip=["Kolom", alt.Tooltip("Total Missing:Q", format=","), "Persentase (%)"],
        )
        .properties(height=240, title="Deteksi Missing Values ('?') pada Dataset Mentah")
    )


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

    return (
        alt.Chart(hist_df)
        .mark_bar(opacity=0.72)
        .encode(
            x=alt.X("bin_start:Q", bin="binned", title=column),
            x2="bin_end:Q",
            y=alt.Y("Jumlah:Q", stack=None, title="Frekuensi"),
            color=alt.Color("Income:N", scale=alt.Scale(domain=INCOME_DOMAIN, range=INCOME_COLORS)),
            tooltip=[
                "Income",
                alt.Tooltip("bin_start:Q", title="Dari", format=".1f"),
                alt.Tooltip("bin_end:Q", title="Sampai", format=".1f"),
                alt.Tooltip("Jumlah:Q", format=","),
            ],
        )
        .properties(height=320, title=f"Distribusi {column} berdasarkan Income")
    )


def plot_numeric_boxplot(df: pd.DataFrame, column: str) -> alt.Chart:
    """Boxplot comparing numeric feature spread across income classes (sampled for speed)."""
    sample = df[[column, "income"]].dropna()
    if len(sample) > 4000:
        sample = sample.sample(4000, random_state=42)

    return (
        alt.Chart(sample)
        .mark_boxplot(extent="min-max", size=48)
        .encode(
            x=alt.X("income:N", sort=INCOME_DOMAIN, title="Kelas Pendapatan"),
            y=alt.Y(f"{column}:Q", title=column),
            color=alt.Color("income:N", scale=alt.Scale(domain=INCOME_DOMAIN, range=INCOME_COLORS), legend=None),
        )
        .properties(height=320, title=f"Boxplot {column} vs Income")
    )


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
            y=alt.Y(f"{column}:N", sort=order, title=column),
            color=alt.Color("income:N", scale=alt.Scale(domain=INCOME_DOMAIN, range=INCOME_COLORS), title="Income"),
            tooltip=[column, "income", alt.Tooltip("Jumlah:Q", format=",")],
        )
        .properties(height=max(260, len(order) * 26), title=f"Jumlah Individu per {column} (Top {len(order)})")
    )

    rate_chart = (
        alt.Chart(totals)
        .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, color="#2563EB")
        .encode(
            x=alt.X("HighRate:Q", title="Persentase Pendapatan >50K (%)", scale=alt.Scale(domain=[0, 100])),
            y=alt.Y(f"{column}:N", sort=order, title=None),
            tooltip=[
                column,
                alt.Tooltip("Total:Q", title="Total Sampel", format=","),
                alt.Tooltip("HighRate:Q", title="Rasio >50K (%)", format=".2f"),
            ],
        )
        .properties(height=max(260, len(order) * 26), title=f"Peluang Pendapatan >50K (%) per {column}")
    )
    return count_chart, rate_chart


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
    rect = base.mark_rect().encode(
        color=alt.Color("Korelasi:Q", scale=alt.Scale(scheme="blueorange", domain=[-1, 1])),
        tooltip=["Fitur X", "Fitur Y", alt.Tooltip("Korelasi:Q", format=".2f")],
    )
    text = base.mark_text(fontSize=11, fontWeight="bold").encode(
        text=alt.Text("Korelasi:Q", format=".2f"),
        color=alt.condition("abs(datum.Korelasi) > 0.45", alt.value("white"), alt.value("black")),
    )
    return (rect + text).properties(height=360, title="Matriks Korelasi Fitur Numerik & Target")


def plot_model_comparison(leaderboard_df: pd.DataFrame) -> alt.Chart:
    """Grouped bar chart comparing core metrics across all trained models."""
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    melted = leaderboard_df.melt(id_vars=["Model"], value_vars=metrics, var_name="Metric", value_name="Score")

    return (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Metric:N", sort=metrics, title="Metrik Evaluasi"),
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1]), title="Skor"),
            xOffset="Model:N",
            color=alt.Color("Model:N", title="Model"),
            tooltip=["Model", "Metric", alt.Tooltip("Score:Q", format=".4f")],
        )
        .properties(height=360, title="Perbandingan Performa Model pada Data Uji")
    )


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
    rect = base.mark_rect().encode(
        color=alt.Color("Jumlah:Q", scale=alt.Scale(scheme="blues"), legend=None),
        tooltip=["Kategori", alt.Tooltip("Jumlah:Q", format=",")],
    )
    text = base.mark_text(fontSize=14, fontWeight="bold", lineBreak="\n").encode(
        text="Label:N",
        color=alt.condition(f"datum.Jumlah > {total * 0.25}", alt.value("white"), alt.value("black")),
    )
    return (rect + text).properties(height=320, title="Confusion Matrix")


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
            x=alt.X("FPR:Q", title="False Positive Rate (1 - Specificity)"),
            y=alt.Y("TPR:Q", title="True Positive Rate (Recall)"),
            color=alt.Color("Model:N", title="Model"),
            tooltip=["Model", alt.Tooltip("FPR:Q", format=".3f"), alt.Tooltip("TPR:Q", format=".3f")],
        )
    )
    return (diag + curves).properties(height=340, title="ROC Curve Comparison")


def plot_pr_curves(evaluations: dict[str, dict[str, Any]]) -> alt.Chart:
    """Overlay Precision-Recall curves for all evaluated models."""
    rows = []
    for name, ev in evaluations.items():
        ap_val = ev["pr_auc"]
        label = f"{name} (PR-AUC = {ap_val:.3f})"
        for rec, prec in zip(ev["pr_curve"]["recall"], ev["pr_curve"]["precision"]):
            rows.append({"Recall": rec, "Precision": prec, "Model": label})
    pr_df = pd.DataFrame(rows)

    return (
        alt.Chart(pr_df)
        .mark_line(strokeWidth=2.5)
        .encode(
            x=alt.X("Recall:Q", title="Recall"),
            y=alt.Y("Precision:Q", title="Precision"),
            color=alt.Color("Model:N", title="Model"),
            tooltip=["Model", alt.Tooltip("Recall:Q", format=".3f"), alt.Tooltip("Precision:Q", format=".3f")],
        )
        .properties(height=340, title="Precision-Recall Curve Comparison")
    )


def plot_feature_importance(importance_df: pd.DataFrame, model_name: str) -> alt.Chart:
    """Horizontal bar chart of permutation feature importance."""
    top_df = importance_df.head(13).copy()
    return (
        alt.Chart(top_df)
        .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, color="#2563EB")
        .encode(
            x=alt.X("Importance:Q", title="Penurunan ROC-AUC saat Fitur Diacak (Permutation Importance)"),
            y=alt.Y("Fitur:N", sort="-x", title="Fitur"),
            tooltip=[
                "Fitur",
                alt.Tooltip("Importance:Q", format=".4f"),
                alt.Tooltip("Std:Q", format=".4f"),
            ],
        )
        .properties(height=340, title=f"Permutation Feature Importance — {model_name}")
    )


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

    return (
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


def plot_kmeans_silhouette(silhouette_df: pd.DataFrame) -> alt.Chart:
    """Line chart of Silhouette Score across K=2..7 for K-Means model selection."""
    line = (
        alt.Chart(silhouette_df)
        .mark_line(point=alt.OverlayMarkDef(size=80, filled=True), strokeWidth=2.5, color="#2563EB")
        .encode(
            x=alt.X("K:O", title="Jumlah Klaster (K)"),
            y=alt.Y("Silhouette Score:Q", title="Silhouette Score"),
            tooltip=["K", alt.Tooltip("Silhouette Score:Q", format=".4f")],
        )
    )
    return line.properties(height=320, title="Evaluasi Silhouette Score (K = 2 sampai 7)")


def plot_kmeans_scatter(scatter_sample: pd.DataFrame, x_col: str, y_col: str) -> alt.Chart:
    """Scatter plot of census individuals colored by K-Means cluster."""
    return (
        alt.Chart(scatter_sample)
        .mark_circle(size=45, opacity=0.65)
        .encode(
            x=alt.X(f"{x_col}:Q", title=x_col),
            y=alt.Y(f"{y_col}:Q", title=y_col),
            color=alt.Color("Klaster:N", title="Klaster"),
            tooltip=["Klaster", x_col, y_col, "income"],
        )
        .properties(height=340, title=f"Sebaran Klaster: {x_col} vs {y_col}")
    )


def plot_kmeans_boxplot(scatter_sample: pd.DataFrame, y_col: str) -> alt.Chart:
    """Boxplot comparing numeric feature distribution across K-Means clusters."""
    return (
        alt.Chart(scatter_sample)
        .mark_boxplot(extent="min-max", size=42)
        .encode(
            x=alt.X("Klaster:N", title="Klaster"),
            y=alt.Y(f"{y_col}:Q", title=y_col),
            color=alt.Color("Klaster:N", legend=None),
        )
        .properties(height=340, title=f"Distribusi {y_col} per Klaster")
    )

