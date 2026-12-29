"""Interactive dashboard of verified project results."""

from __future__ import annotations

import streamlit as st

from src.charts import (
    ablation_bars,
    benchmark_bars,
    confusion_heatmap,
    forest_plot,
    label_distribution_bars,
    permutation_bars,
    shap_bars,
)
from src.results_data import (
    CONFUSION_HYBRID_PCT,
    HEADLINE,
    benchmark_table,
    figure_path,
    load_table,
    pretty_benchmark_table,
)


def render() -> None:
    st.title("Model Results Dashboard")

    tabs = st.tabs(
        [
            "Benchmark",
            "Significance",
            "Per-class results",
            "Ablation",
            "Explainability",
            "Dataset",
        ]
    )

    with tabs[0]:
        st.subheader("Benchmark")
        st.caption("Text-only 5-seed Macro-F1 is 0.8882 ± 0.0033 on the Ablation tab.")
        bench = benchmark_table()
        st.plotly_chart(benchmark_bars(bench), width="stretch")
        pretty = pretty_benchmark_table()
        st.dataframe(pretty, width="stretch", hide_index=True)
        st.image(
            str(figure_path("fig_model_benchmark_errorbars.png")),
            caption="Benchmark figure.",
        )
        st.markdown(
            f"""
            <div class="note-box">
            The Parallel Hybrid reaches Macro-F1 {HEADLINE['macro_f1_mean']:.4f} ± {HEADLINE['macro_f1_sd']:.4f}.
            It is stronger than the classical baselines and Conv1D, tied with GRU, and slightly behind
            LSTM, Bi-LSTM + Conv1D and the soft-voting ensembles. The hybrid is competitive, not superior.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tabs[1]:
        st.subheader("Paired bootstrap")
        st.caption(
            "Hybrid minus comparator, from 5-seed-averaged probabilities and 1,000 resamples "
            "of the 134,261 test tweets."
        )
        bootstrap = load_table("tbl_paired_bootstrap.csv")
        st.plotly_chart(forest_plot(bootstrap), width="stretch")
        st.dataframe(bootstrap, width="stretch", hide_index=True)
        st.subheader("Seed-level test")
        st.caption(
            "Macro-F1 paired by seed, n = 5. The LSTM difference is not significant here (p = 0.379)."
        )
        st.dataframe(load_table("tbl_seed_paired_test.csv"), width="stretch", hide_index=True)

    with tabs[2]:
        st.subheader("Classification report")
        st.caption(
            "Seed-averaged probabilities. Accuracy 0.9083, Macro-F1 0.8920."
        )
        report = load_table("tbl_classification_report_hybrid.csv")
        st.dataframe(report, width="stretch", hide_index=True)
        st.plotly_chart(confusion_heatmap(CONFUSION_HYBRID_PCT), width="stretch")
        st.caption(
            "Row-normalised percentages from the write-up. "
            "Negative: 89.3% Negative, 4.7% Neutral, 6.0% Positive. "
            "Neutral: 4.3% Negative, 92.6% Neutral, 3.1% Positive. "
            "Positive: 6.4% Negative, 3.3% Neutral, 90.3% Positive."
        )
        left, right = st.columns(2)
        left.image(
            str(figure_path("fig_confusion_matrix_hybrid.png")),
            caption="Hybrid confusion matrix.",
        )
        right.image(
            str(figure_path("fig_confusion_matrix_best_ensemble.png")),
            caption="Best ensemble confusion matrix.",
        )
        st.image(
            str(figure_path("fig_learning_curves.png")),
            caption="Seed 42 learning curves.",
        )
        st.info(
            "Negative is the weakest class on precision (0.7644). Many tweets predicted Negative "
            "are actually Neutral or Positive."
        )

    with tabs[3]:
        st.subheader("Ablation")
        ablation = load_table("tbl_ablation_study.csv")
        st.plotly_chart(ablation_bars(ablation), width="stretch")
        st.dataframe(ablation, width="stretch", hide_index=True)
        boot = load_table("tbl_ablation_bootstrap.csv")
        st.dataframe(boot, width="stretch", hide_index=True)
        st.markdown(
            """
            <div class="note-box">
            Metadata-only Macro-F1 is 0.3655. Text-only is 0.8882. The full multimodal hybrid is 0.8872.
            The ablation bootstrap finds a tiny decrease of 0.0015 when metadata is added.
            Metadata adds no benefit.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.image(
            str(figure_path("fig_ablation_study.png")),
            caption="Ablation figure.",
        )

    with tabs[4]:
        st.subheader("Permutation importance")
        perm = load_table("tbl_permutation_importance.csv")
        st.plotly_chart(permutation_bars(perm), width="stretch")
        st.dataframe(perm, width="stretch", hide_index=True)
        st.caption(
            "Shuffling the text block drops Macro-F1 by 0.5533. "
            "Shuffling any metadata feature changes it by at most 0.00015. "
            "The figure below shows only the metadata bars."
        )
        st.image(
            str(figure_path("fig_permutation_importance.png")),
            caption="Metadata permutation figure.",
        )

        st.subheader("SHAP")
        shap = load_table("tbl_shap_metadata.csv")
        st.plotly_chart(shap_bars(shap), width="stretch")
        st.dataframe(shap, width="stretch", hide_index=True)
        st.image(
            str(figure_path("fig_shap_metadata_beeswarm.png")),
            caption="Positive-class SHAP beeswarm.",
        )

        st.subheader("Token occlusion")
        st.caption(
            "Top tokens from 300 test tweets, seen at least 3 times. "
            "Several rest on 3 to 9 occurrences, so the ranking is illustrative."
        )
        st.dataframe(load_table("tbl_token_occlusion_top.csv"), width="stretch", hide_index=True)
        st.image(
            str(figure_path("fig_token_occlusion.png")),
            caption="Token occlusion figure.",
        )

    with tabs[5]:
        st.subheader("Dataset")
        labels = load_table("tbl_label_distribution.csv")
        st.plotly_chart(label_distribution_bars(labels), width="stretch")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Raw rows", f"{HEADLINE['raw_rows']:,}")
        c2.metric("Modelled tweets", f"{HEADLINE['modelled_tweets']:,}")
        c3.metric("Cohen's κ", f"{HEADLINE['kappa']:.4f}")
        c4.metric("Positive share", f"{HEADLINE['positive_pct']:.1f}%")
        st.write(
            f"VADER labels: Positive {HEADLINE['positive_pct']:.1f}%, "
            f"Neutral {HEADLINE['neutral_pct']:.1f}%, "
            f"Negative {HEADLINE['negative_pct']:.1f}%. "
            "Cohen's kappa is 0.4250 against the dataset binary sentiment column."
        )
        st.dataframe(load_table("tbl_preprocessing_log.csv"), width="stretch", hide_index=True)
        st.dataframe(load_table("tbl_split.csv"), width="stretch", hide_index=True)
        st.dataframe(load_table("tbl_label_agreement.csv"), width="stretch", hide_index=True)
        st.dataframe(load_table("tbl_label_crosstab.csv"), width="stretch", hide_index=True)

        st.subheader("Mutual information")
        st.caption(
            "user_followers MI is 0.0367. The best text n-gram, project, is 0.0363. "
            "Similar univariate MI does not mean metadata is predictive."
        )
        st.dataframe(load_table("tbl_mi_summary.csv"), width="stretch", hide_index=True)
        st.dataframe(load_table("tbl_mutual_information.csv"), width="stretch", hide_index=True)
        st.image(
            str(figure_path("fig_mutual_information.png")),
            caption="Mutual information.",
        )

        gallery = [
            ("fig_label_distribution.png", "Label distribution"),
            ("fig_eda_tweet_length.png", "Tweet length"),
            ("fig_eda_metadata.png", "User metadata"),
            ("fig_eda_hashtags.png", "Top hashtags (100k-tweet sample)"),
            ("fig_eda_timeline.png", "Collection timeline, February to August 2021"),
        ]
        for name, caption in gallery:
            st.image(str(figure_path(name)), caption=caption)
