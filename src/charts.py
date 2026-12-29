"""Plotly charts with the project sentiment colours."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.theme import NAVY, NEGATIVE, NEUTRAL, POSITIVE, SENTIMENT_COLOURS

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=NAVY, family="Source Sans Pro, sans-serif"),
    margin=dict(l=40, r=20, t=50, b=40),
)


def probability_bar(probabilities: dict[str, float]) -> go.Figure:
    labels = ["Negative", "Neutral", "Positive"]
    values = [probabilities[label] for label in labels]
    colours = [SENTIMENT_COLOURS[label] for label in labels]
    figure = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=colours,
            text=[f"{value:.1%}" for value in values],
            textposition="outside",
        )
    )
    figure.update_layout(
        title="Class probabilities",
        yaxis=dict(range=[0, 1.12], tickformat=".0%", title="Probability"),
        xaxis_title="",
        showlegend=False,
        height=340,
        **PLOTLY_LAYOUT,
    )
    return figure


def sentiment_distribution(labels: pd.Series) -> go.Figure:
    counts = (
        labels.value_counts()
        .reindex(["Negative", "Neutral", "Positive"])
        .fillna(0)
        .astype(int)
    )
    figure = go.Figure(
        go.Bar(
            x=counts.index.tolist(),
            y=counts.values.tolist(),
            marker_color=[NEGATIVE, NEUTRAL, POSITIVE],
            text=counts.values.tolist(),
            textposition="outside",
        )
    )
    figure.update_layout(
        title="Predicted sentiment distribution",
        yaxis_title="Tweets",
        height=340,
        **PLOTLY_LAYOUT,
    )
    return figure


def sentiment_over_time(frame: pd.DataFrame, date_col: str) -> go.Figure | None:
    work = frame[[date_col, "predicted_label"]].copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work = work.dropna(subset=[date_col])
    if work.empty:
        return None
    work["day"] = work[date_col].dt.floor("D")
    grouped = (
        work.groupby(["day", "predicted_label"])
        .size()
        .rename("tweets")
        .reset_index()
    )
    figure = px.bar(
        grouped,
        x="day",
        y="tweets",
        color="predicted_label",
        color_discrete_map=SENTIMENT_COLOURS,
        barmode="stack",
        category_orders={"predicted_label": ["Negative", "Neutral", "Positive"]},
    )
    figure.update_layout(
        title="Predicted sentiment over time",
        xaxis_title="Date",
        yaxis_title="Tweets",
        height=360,
        legend_title="Sentiment",
        **PLOTLY_LAYOUT,
    )
    figure.update_xaxes(dtick=86400000, tickformat="%d %b")
    return figure


def occlusion_bar(occlusion: list[dict], predicted: str) -> go.Figure:
    tokens = [item["token"] for item in occlusion]
    drops = [item["drop"] for item in occlusion]
    colours = [SENTIMENT_COLOURS[predicted] if drop >= 0 else "#8A8175" for drop in drops]
    figure = go.Figure(
        go.Bar(
            x=drops,
            y=tokens,
            orientation="h",
            marker_color=colours,
            hovertemplate="%{y}: %{x:.4f}<extra></extra>",
        )
    )
    figure.update_layout(
        title="Token occlusion: change in predicted-class probability",
        xaxis_title="Probability drop when the word is masked",
        yaxis=dict(autorange="reversed"),
        height=max(280, 28 * len(tokens) + 80),
        **PLOTLY_LAYOUT,
    )
    return figure


def benchmark_bars(frame: pd.DataFrame) -> go.Figure:
    plot = frame.sort_values("Macro-F1 mean", ascending=True)
    colours = [
        "#C4A35A" if "Parallel Hybrid NN (proposed)" == name and "random" not in name
        else NAVY
        for name in plot["Model"]
    ]
    figure = go.Figure(
        go.Bar(
            x=plot["Macro-F1 mean"],
            y=plot["Model"],
            orientation="h",
            marker_color=colours,
            error_x=dict(type="data", array=plot["Macro-F1 sd"], color="#5C6773"),
            hovertemplate="%{y}<br>Macro-F1 %{x:.4f}<extra></extra>",
        )
    )
    figure.update_layout(
        title="Test Macro-F1, mean ± SD over 5 seeds",
        xaxis_title="Macro-F1",
        xaxis=dict(range=[0.3, 0.95]),
        height=520,
        **PLOTLY_LAYOUT,
    )
    return figure


def forest_plot(frame: pd.DataFrame) -> go.Figure:
    plot = frame.copy()
    plot["label"] = plot["Comparison"].str.replace(
        "Parallel Hybrid NN (proposed) vs ", "", regex=False
    )
    plot = plot.iloc[::-1]
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=plot["mean_diff"],
            y=plot["label"],
            mode="markers",
            marker=dict(size=10, color=NAVY),
            error_x=dict(
                type="data",
                symmetric=False,
                array=plot["CI95_high"] - plot["mean_diff"],
                arrayminus=plot["mean_diff"] - plot["CI95_low"],
                color="#5C6773",
            ),
            hovertemplate="%{y}<br>diff %{x:.4f}<extra></extra>",
        )
    )
    figure.add_vline(x=0, line_dash="dash", line_color="#8A8175")
    figure.update_layout(
        title="Paired bootstrap: hybrid minus comparator (Macro-F1)",
        xaxis_title="Mean difference (positive = hybrid higher)",
        height=520,
        **PLOTLY_LAYOUT,
    )
    return figure


def ablation_bars(frame: pd.DataFrame) -> go.Figure:
    figure = go.Figure(
        go.Bar(
            x=frame["Model"],
            y=frame["Macro-F1 mean"],
            marker_color=[
                "#C4A35A" if "Full Multi-Modal" in name else NAVY
                for name in frame["Model"]
            ],
            error_y=dict(type="data", array=frame["Macro-F1 std"], color="#5C6773"),
            text=[f"{value:.4f}" for value in frame["Macro-F1 mean"]],
            textposition="outside",
        )
    )
    figure.update_layout(
        title="Ablation study: 5-seed Macro-F1",
        yaxis=dict(range=[0, 1.05], title="Macro-F1"),
        height=420,
        **PLOTLY_LAYOUT,
    )
    return figure


def permutation_bars(frame: pd.DataFrame) -> go.Figure:
    plot = frame.copy()
    figure = go.Figure(
        go.Bar(
            x=plot["Macro-F1 Drop (mean)"],
            y=plot["Feature"],
            orientation="h",
            marker_color=[
                "#C4A35A" if "TEXT" in str(name) else NAVY for name in plot["Feature"]
            ],
            error_x=dict(type="data", array=plot["SD"], color="#5C6773"),
        )
    )
    figure.update_layout(
        title="Permutation importance: Macro-F1 drop when shuffled",
        xaxis_title="Mean drop",
        height=360,
        **PLOTLY_LAYOUT,
    )
    return figure


def shap_bars(frame: pd.DataFrame) -> go.Figure:
    figure = go.Figure(
        go.Bar(
            x=frame["Mean |SHAP| (All)"],
            y=frame["Feature"],
            orientation="h",
            marker_color=NAVY,
        )
    )
    figure.update_layout(
        title="Mean absolute SHAP value of metadata features",
        xaxis_title="Mean absolute SHAP",
        height=320,
        **PLOTLY_LAYOUT,
    )
    return figure


def label_distribution_bars(frame: pd.DataFrame) -> go.Figure:
    figure = go.Figure(
        go.Bar(
            x=frame["label"],
            y=frame["count"],
            marker_color=[NEGATIVE, NEUTRAL, POSITIVE],
            text=[f"{count:,}<br>{pct}%" for count, pct in zip(frame["count"], frame["%"])],
            textposition="outside",
        )
    )
    figure.update_layout(
        title="VADER label distribution (671,304 tweets)",
        yaxis_title="Tweets",
        height=360,
        **PLOTLY_LAYOUT,
    )
    return figure


def confusion_heatmap(matrix: dict[str, dict[str, float]]) -> go.Figure:
    labels = ["Negative", "Neutral", "Positive"]
    z = [[matrix[actual][pred] for pred in labels] for actual in labels]
    figure = go.Figure(
        go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            colorscale=[[0, "#F4F1EA"], [1, NAVY]],
            text=[[f"{value:.1f}%" for value in row] for row in z],
            texttemplate="%{text}",
            hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{z:.1f}%<extra></extra>",
            colorbar=dict(title="% of actual"),
        )
    )
    figure.update_layout(
        title="Hybrid confusion matrix, row-normalised (seed-averaged)",
        xaxis_title="Predicted",
        yaxis_title="Actual",
        yaxis=dict(autorange="reversed"),
        height=400,
        **PLOTLY_LAYOUT,
    )
    return figure
