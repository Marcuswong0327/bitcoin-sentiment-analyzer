"""Home / About page."""

from __future__ import annotations

import streamlit as st

from src.results_data import HEADLINE
from src.theme import kpi_card


def render() -> None:
    st.markdown(
        """
        <div class="hero">
            <h1>Bitcoin sentiment analysis</h1>
            <p>Parallel Hybrid Neural Network (Conv1D + LSTM + GRU) using Twitter/X data</p>
            <p>WIH3001 Data Science Project · Universiti Malaya · Wong Shi Quan (24004617)</p>
            <p>Supervisor: Prof. Ts. Dr. Vimala a/p Balakrishnan</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("What this app does")
    st.write(
        "This demonstration app labels a Bitcoin-related tweet as **Negative**, "
        "**Neutral** or **Positive**. It uses the saved seed-42 Parallel Hybrid model "
        "from the Final Year Project. You can analyse one tweet, score a batch of tweets, "
        "and inspect the verified experimental results."
    )

    st.subheader("Who it is for")
    cols = st.columns(3)
    audiences = [
        ("Crypto investors", "A quick reading of the tone of Bitcoin discussion on Twitter/X."),
        ("Analysts", "Batch scoring of exported tweets, with charts and a downloadable table."),
        ("Researchers and examiners", "A transparent view of preprocessing, predictions and project results."),
    ]
    for column, (title, body) in zip(cols, audiences):
        column.markdown(
            f'<div class="step-card"><strong>{title}</strong><p class="small-muted">{body}</p></div>',
            unsafe_allow_html=True,
        )

    st.subheader("How to use it in 3 steps")
    steps = st.columns(3)
    how = [
        ("1. Open Analyse a Tweet", "Paste a tweet or click an example. Optional account metadata can be added."),
        ("2. Read the prediction", "The app shows the label, confidence, class probabilities and the cleaned text."),
        ("3. Check the explanation", "Word highlighting shows which cleaned words supported or opposed the prediction."),
    ]
    for column, (title, body) in zip(steps, how):
        column.markdown(
            f'<div class="step-card"><strong>{title}</strong><p class="small-muted">{body}</p></div>',
            unsafe_allow_html=True,
        )

    st.subheader("Project summary")
    st.write(
        "The study cleaned and de-duplicated a public Bitcoin tweet collection, labelled "
        "tweets with VADER, and compared classical models with deep networks. The proposed "
        "model is a **Parallel Hybrid**: a shared Word2Vec-initialised embedding feeds "
        "Conv1D, LSTM and GRU branches, which are concatenated with a small metadata branch "
        "and a 3-class softmax."
    )

    st.subheader("Headline results")
    st.caption(
        "Five-seed mean ± SD on 134,261 test tweets drawn from 671,304 cleaned, de-duplicated tweets."
    )
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        kpi_card("Macro-F1", f"{HEADLINE['macro_f1_mean']:.4f}", f"± {HEADLINE['macro_f1_sd']:.4f}"),
        unsafe_allow_html=True,
    )
    k2.markdown(
        kpi_card("Accuracy", f"{HEADLINE['accuracy_mean']:.4f}", f"± {HEADLINE['accuracy_sd']:.4f}"),
        unsafe_allow_html=True,
    )
    k3.markdown(
        kpi_card("ROC-AUC", f"{HEADLINE['roc_auc_mean']:.4f}", f"± {HEADLINE['roc_auc_sd']:.4f}"),
        unsafe_allow_html=True,
    )
    k4.markdown(
        kpi_card("Test tweets", f"{HEADLINE['test_tweets']:,}", "20% stratified hold-out"),
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="note-box">
        <strong>Honest reading of the results.</strong>
        The Parallel Hybrid is competitive with the other deep models, and it is not the strongest
        model in the benchmark. Soft-voting ensembles and Bi-LSTM + Conv1D score slightly higher.
        Adding user metadata gives no benefit over text alone. The training labels were generated
        by VADER, so the model learns to reproduce a lexicon-based labeller rather than human judgement.
        Live predictions in this app come from the single seed-42 model; the headline figures above
        are five-seed averages.
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Project details"):
        st.write(
            "- Course: WIH3001 Data Science Project, Universiti Malaya\n"
            "- Student: Wong Shi Quan, matric 24004617\n"
            "- Supervisor: Prof. Ts. Dr. Vimala a/p Balakrishnan\n"
            "- Model served here: Parallel Hybrid, Word2Vec initialisation, seed 42, full multimodal inputs\n"
            "- Classes: Negative, Neutral, Positive"
        )
