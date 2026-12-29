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
            <p>WIH3001 Data Science Project, Universiti Malaya</p>
            <p>Wong Shi Quan (24004617)</p>
            <p>Supervisor: Prof. Ts. Dr. Vimala a/p Balakrishnan</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("What this app does")
    st.write(
        "Labels a Bitcoin tweet as Negative, Neutral or Positive, using the seed-42 "
        "Parallel Hybrid model."
    )

    st.subheader("Who it is for")
    cols = st.columns(3)
    audiences = [
        ("Crypto investors", "Tone of Bitcoin discussion on Twitter/X."),
        ("Analysts", "Batch scoring of exported tweets."),
        ("Researchers and examiners", "Preprocessing, predictions and project results."),
    ]
    for column, (title, body) in zip(cols, audiences):
        column.markdown(
            f'<div class="step-card"><strong>{title}</strong><p class="small-muted">{body}</p></div>',
            unsafe_allow_html=True,
        )

    st.subheader("How to use it in 3 steps")
    steps = st.columns(3)
    how = [
        ("1. Analyse a tweet", "Paste a tweet or choose an example."),
        ("2. Read the prediction", "Label, confidence and cleaned text."),
        ("3. Check the explanation", "Which words supported the prediction."),
    ]
    for column, (title, body) in zip(steps, how):
        column.markdown(
            f'<div class="step-card"><strong>{title}</strong><p class="small-muted">{body}</p></div>',
            unsafe_allow_html=True,
        )

    st.subheader("Project summary")
    st.write(
        "The study cleaned a public Bitcoin tweet collection, labelled tweets with VADER, "
        "and compared classical models with deep networks. The proposed model is a Parallel "
        "Hybrid: a shared embedding feeds Conv1D, LSTM and GRU branches, joined with a small "
        "metadata branch and a 3-class softmax."
    )

    st.subheader("Headline results")
    st.caption(
        "Five-seed mean and SD on 134,261 test tweets from 671,304 cleaned tweets."
    )
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        kpi_card("Macro-F1", f"{HEADLINE['macro_f1_mean']:.4f}", f"SD {HEADLINE['macro_f1_sd']:.4f}"),
        unsafe_allow_html=True,
    )
    k2.markdown(
        kpi_card("Accuracy", f"{HEADLINE['accuracy_mean']:.4f}", f"SD {HEADLINE['accuracy_sd']:.4f}"),
        unsafe_allow_html=True,
    )
    k3.markdown(
        kpi_card("ROC-AUC", f"{HEADLINE['roc_auc_mean']:.4f}", f"SD {HEADLINE['roc_auc_sd']:.4f}"),
        unsafe_allow_html=True,
    )
    k4.markdown(
        kpi_card("Test tweets", f"{HEADLINE['test_tweets']:,}", "20% stratified hold-out"),
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="note-box">
        <strong>Results note.</strong>
        The Parallel Hybrid is competitive with the other deep models, and it is not the strongest
        model in the benchmark. Soft-voting ensembles and Bi-LSTM + Conv1D score slightly higher.
        Adding user metadata gives no benefit over text alone. The training labels were generated
        by VADER, so the model learns to reproduce a lexicon-based labeller rather than human judgement.
        Live predictions use the seed-42 model. The headline figures above are five-seed averages.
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
